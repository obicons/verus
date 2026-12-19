# Upper bounds: assumptions

The terms used here are defined in the [glossary](../../GLOSSARY.md). The upper bounds in
[`ATTACKER-AND-BOUNDS.md`](ATTACKER-AND-BOUNDS.md) are proofs that rest on the assumptions below.
Everything else is computed with bounded rounding or checked exactly, so it is not listed.

## All models

1. **Threat model.** One fixed set of sensors is forged for the whole episode, at least the
   model's required number of sensors stay truthful, and the CUSUM alarm is never raised (the
   sensor-attack setting of `attack-spec.json`).

2. **Start.** The episode starts from the converged start: the estimation error is within the
   bundle's `start_error_kf`, the design file's `case_b.initial_error_bound`
   ([`ASSUMPTIONS.md`](../../ASSUMPTIONS.md) 4.9).

3. **Plant.** The plant follows its SysML equations exactly, with the input held constant over
   each hold.

4. **Truthful sensors.** A truthful reading equals the true state within the SysML sensor error
   (the pipeline's `measurement_error`; for the reactor's temperature sensors, also within the
   calibration offset).

5. **Runtime loop.** The runtime runs each decision in this order:
   1. read the packet;
   2. update the CUSUM;
   3. correct the estimate;
   4. compute the box centre;
   5. apply the shield;
   6. send the input to the actuator.

   An alarm or a refusal ends the episode. Each reading measures the state one hold earlier for
   the buck, the pendulum, the tanks and the reactor, and the current state for the motor. For the
   tanks and the reactor, the box is centred at the estimate predicted over the last hold, with
   half-widths the box radius (`box_radius` of the radius file).

   This order is taken from the runtime code, not derived. For the buck, motor and pendulum it is
   confirmed by testing: the copy of the loop reproduces the runtime's executed inputs exactly.
   The runtime's native decision keeps the CUSUM sum as an upward-rounded upper bound on the exact
   sum, so it admits a subset of what exact arithmetic admits.

6. **Shield.** The shield is the run's generated table, queried through `lookup.cpp`. The bounds
   use the fact that a larger box never admits more inputs. This holds because, within a table
   cell, each row reaches its extremes at the corners, and the query evaluates every corner; each
   run checks the row shapes that guarantee this. The reactor's recovery pieces also depend on the
   band, which the readings drive, so the bound allows any band: it takes the union of the pieces
   of the cells the box touches. With `--true-cell` it takes the union of the pieces of the cells that
   meet the true state's cell. That rests on the certificate's band step (the band holds the true z),
   which is proven, not assumed, and on the true state lying inside the box, which the program checks
   (`--eh` at most the runtime's box radius).

## Buck only

7. **Binary64 `tanh`.** glibc's binary64 `tanh` is within 4 ulp of the exact value; its
   documentation states about 2.

8. **Binary32 `tanh`.** The controller network runs natively and uses glibc's binary32 `tanhf`
   (glibc 2.43). Its error, at most 2.98e-8 (0.5 ulp: correctly rounded), was measured over every
   finite binary32 input on the three compute machines.

9. **Controller memory.** The controller's memory input (its time within the voltage tolerance)
   is constant while the episode continues. This follows from the code: the controller's voltage
   tolerance equals the completion condition's.

## Motor, pendulum, tanks and reactor

No further assumptions: these bounds hold for any controller. The tanks and reactor radii are not
assumed either: `tanks_radius.py` derives them and checks that they cover every reached cell.

With `--eh-certificate` (motor and pendulum), the centre error is at most the certified radius, plus the
box's outward rounding. That is the linear models' certificate (the combined proof): the true state stays
inside the shield's box for every hidden attack. It is proven, not assumed, and it holds for any
controller, because the KF's estimation error does not depend on the input.
