# Native shield of training and evaluation

This folder holds the shield of training and evaluation as generated native code. That shield is
the **base pipeline's shield** (the base pipeline is the pipeline without an attacker): the shield
of training and evaluation, which decides on the SysML sensor readings, for every plant state
those readings allow ([`ASSUMPTIONS.md`](../../ASSUMPTIONS.md) 1.2). Here it runs as one native
C++ call per **decision** (each time the controller proposes an input, which is then held constant
for one control period, the **hold**), for the five continuous models, and returns the Python reference's results bit for bit: the same
state box, the same admitted interval of inputs, the same executed input, the same refusal and
message.

| File | Contents |
|---|---|
| [`__init__.py`](__init__.py) | Loading the library and attaching the native path to the training adapters (`attach`, `enabled`) |
| [`generate.py`](generate.py) | Writes each model's constants and builds the library |
| [`reactor.py`](reactor.py) | The reactor's native shield, with its reaction-invariant band |
| [`shield.h`](shield.h) | The fixed C++ text (no model constant) |

The terms not explained here are in the [glossary](../../GLOSSARY.md).

## How it is used

- `CLARITY_NATIVE_SHIELD=0` selects the Python reference path (in
  `clarity/numpy_backend/runtime_adapters.py`: the `_reference_*` methods and
  `PendulumAdapter._sensor_box`). Otherwise the adapters attach the native path when they are
  constructed (the reactor when it builds its first episode's band, whose constants every episode
  shares).
- `generate.py` writes each model's constants from the records the reference reads: the SysML
  sensor step and the reading delay (a reading that arrives one hold late) through
  `clarity.sensor_box.SensorBox`, the exact held-input map (the plant's exact motion over one
  hold with the input held), the shield and table objects, and the band and plant constants. It
  builds `build/<key>/libshield.so` with `clarity.taylor_lookup.common.NATIVE_FLAGS`, under the
  same build lock and key scheme as [`../native_step/`](../native_step/README.md) (`<key>` hashes
  the source, `shield.h`, the flags and the compiler).
- The shield tables are evaluated by `lookup.cpp`'s `lookup_interval` through the already loaded
  `liblookup.so` ([`../taylor_lookup/`](../taylor_lookup/README.md)). The error-free
  transformations (TwoSum and TwoProduct: a rounded sum or product together with its exact
  rounding error) and the compensated dot product (Dot2, a dot product that carries its own
  rounding error) are `clarity/native_step/core.h`'s (the same
  text). The double-double primitives (arithmetic on a value held as the sum of two
  IEEE binary64, double-precision, numbers; below) are kept out of line: between decisions the plant
  simulation evicts the caches, so a small text matters more than call overhead.
- A decision the native error bounds cannot prove returns `FALLBACK` and runs on the reference
  path. For the reactor, the reference band then gets the native band state first and gives it back
  afterwards.

## Why the doubles are the reference's

**Affine box (pendulum, buck, motor).** For one read per plant state, every endpoint of the
reference box (`SensorBox.box`, then `outward`) is the double next to the nearest double of an exact
rational `X`. `X` is affine in the readings `y`, their magnitudes `|y|` and the executed input `u`.
Its exact coefficients depend only on the signs of `w_j = B_j u + offset_j`, so `generate.affine_box`
computes them once per sign pattern.

- The native side evaluates `X` with the compensated dot product (Ogita, Rump and Oishi's Dot2,
  with the running bound of `core.h`'s `affine`).
- When `|X - r|` is below half the gap around `r`, `r` is the nearest double.
- Otherwise `refine()` finds the sign of `X` minus each neighbouring midpoint exactly: it uses the
  coefficients split into four binary64 parts, TwoProduct and Shewchuk's Grow-Expansion (exact
  sums of floating-point expansions). The residual error is bounded by the coefficients'
  representation error.
- The motor's bridge allowance (the binary64 budget of the motor's voltage conversion,
  `clarity/dc_motor/bridge.py`: the smallest double `>= lo + budget`) and its limit tests are
  decided exactly the same way (TwoSum, and the sign of the residual against the exact brackets
  of the constant).

**Tanks' Picard carry, reactor band (double-double emulation).** The tanks' box is carried over
the previous hold by Picard enclosures (guaranteed bounds from Picard iteration,
`clarity.prepared_devices.tanks_plant`), and the reactor's band is the interval of the reaction
invariant z = T + λC that the temperature readings allow (`clarity/cstr/invariant_band.py`). Both
are emulated in double-double: a value `D {h, l, e}` stands for the reference's exact rational
`X`, with `|X - (h + l)| <= e`.

- Each operation adds its rounding errors, bounded by `u = 2^-53` of each result (round to
  nearest). Additions are exact in the subnormal range, products are guarded below `2^-900`, and
  every bound is summed upward with the next-double rounding.
- The input errors propagate through `|va| eb + |vb| ea + ea eb` (products),
  `e / sqrt(x - e)` (square root) and `(ea + |q| eb) / |b|` (quotient).
- Square root: one Newton step, with error at most `d^2/(2 r^3)`.
- `exp`: `x = k ln2/64 + r` with `|r| <= 0.0055`, a Taylor polynomial of degree 12 evaluated in
  `D`, and the remainder `|r|^13/13! e^|r|`.
- The reference's branches are taken only when the bound proves them. These are the Picard
  containment, positivity, the sign tests, the band cut and the `2^-64` grid floors.
- When a `min`/`max` is undecided, the result is the union, with the larger error.
- The final doubles are taken only when the bound proves the nearest. Anything else is `FALLBACK`.

**Arb.** The reference computes some endpoints with Arb (a C library for arbitrary-precision
interval arithmetic): 256-bit `sqrt` and `exp`, and 128-bit band products. Those are taken
within `2^-200` (`2^-100` for the band products, the balls' widths counted twice) of the exact
values. This assumption is used only to reproduce the reference's doubles. With the exact values
the same algorithm is a proven enclosure, and every native result holds for all endpoints within
that allowance. So the native box is sound whatever Arb returns. The evaluation-episode comparison
checks that the doubles are identical.

## Margins

The native path adds no margin and widens nothing. It computes the reference's own enclosures and
rounds them as the reference does. The base pipeline's shield's simulator margins (relative `1e-12` for
affine holds, `1e-9` cm for the tanks; [`ASSUMPTIONS.md`](../../ASSUMPTIONS.md) 1.2, not proven)
are unchanged.
