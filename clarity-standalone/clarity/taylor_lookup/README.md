# First-order Taylor table shield

This package is the safety shield of the five continuous models, the **first-order Taylor table
shield**, and the only shield they use. It holds the code that builds the shield's tables offline
and the native evaluator that looks them up at run time; the tables themselves are generated, not
committed. In short, for each cell of a grid over the state space the tables hold **rows**,
bounds on the control input that keep every safety limit over the next **hold** (the control
period during which the input is held constant); the **recovery rows** also keep the end of the
hold inside the **recovery region**, a set of states from which a proven backup controller keeps
the system safe. [How it decides](#how-it-decides) and [Generating the tables](#generating-the-tables)
give the details. The terms not explained here are in the [glossary](../../GLOSSARY.md).

## Files

| File | Contents |
|---|---|
| [`lookup.cpp`](lookup.cpp), [`lookup.py`](lookup.py) | The native table evaluator and its Python interface. `liblookup.so` is compiled with g++ from `lookup.cpp` and the generated `motor_source.h` on each machine at first use, and again when those sources, the compiler flags or the compiler change (`common.build_native`, which records them in `liblookup.stamp`; both files are generated) |
| [`adapters.py`](adapters.py) | The shield for each model: table admission, recovery check, nearest admitted input, refusal. Each class extends the model's own shield class (in `clarity/pendulum/`, `dc_motor/`, `cstr/`, `prepared_devices/`), replacing only its prediction with the table lookup |
| [`common.py`](common.py) | The native build (`build_native`, the compiler flags `NATIVE_FLAGS`, the build lock `build_lock` that the native folders share) and the exact arithmetic helpers of the offline construction |
| [`regenerate.py`](regenerate.py) | The table build and its build key (the hashes of everything the build reads; [below](#generating-the-tables)) |
| [`table_inputs.py`](table_inputs.py) | Computes the table inputs (`inputs/<model>.json`) from the SysML model, its DSTL companion (the SysML file, generated from the model, that states its safety limits, input limits and completion condition as temporal-logic formulas) and the section `tables` of the design file (`sysml-models/uniform/<model>/design.json`, the choices that are not facts about the system) |
| [`recovery_region.py`](recovery_region.py) | Reads the recovery region files; run as `python -m clarity.taylor_lookup.recovery_region`, it runs the exact checker of every region (`--check` takes a comma list of models; default all) |
| [`prepare.py`](prepare.py), [`offline.py`](offline.py), [`taylor_rate.py`](taylor_rate.py) | Offline table construction (not imported by the run-time shield); `prepare.py` also writes `preparation.json` (the per-model record of the prepared tables) and `motor_source.h` (the DC motor's constants for `lookup.cpp`), both generated |
| `payload/<model>.bin` | The tables of the five continuous models (generated) |
| `payload/reactor-recovery.npz`, `payload/tanks-recovery.npz` | The recovery rows of the reactor and the coupled tanks (generated) |
| `inputs/` | The table inputs per model (generated): the plant constants read from the SysML model, the grid edges and domain, the remainder and derivative bounds, the recovery regions (`<model>-recovery-region.json`) and, for the coupled tanks and the exothermic reactor, the recovery rows with their ellipsoid indices (`<model>-recovery-rows.json`) |
| `manifest.json`, `build-key.json` | The SHA-256 hash of every file in `payload/` and `inputs/`, and per model the table's grid, cell count and the hash of the SysML source it was built from; the build key ([below](#generating-the-tables)). Both are generated |

Before first use, `lookup.py` checks every file hash in `manifest.json`; a changed table or
input file stops the shield. A changed SysML model changes the build key, so the next command
that needs the tables rebuilds them.

## How it decides

The shield decides once per hold. For the state at the start of the hold and a proposed input, the
first-order prediction of each constrained quantity y (a quantity that a safety limit bounds) is

    y(s) = y(0) + s · f_y(x, u),        0 ≤ s ≤ hold length,

where x is the state, u the input and f_y(x, u) the rate of change of y given by the SysML
dynamics.

A signed bound on the second derivative of y bounds the remainder of this prediction by `s²/2`
times that bound. Bernstein bounds (bounds on a polynomial over an interval, read from its
coefficients in the Bernstein polynomial basis) remove the time variable `s` offline. What
remains is, for each cell of a grid over the state space, an interval of inputs that keep every
SysML safety limit for the whole hold. These are the **tables**. Each cell stores **rows**:
affine functions of the cell's **features** (the state coordinates and, depending on the table,
their product or their magnitudes). A row is a lower bound on the input, an upper bound on the
input, or a **condition row**, which must be at least 0; the cell's interval at a state is the
intersection of its bounds. **Recovery rows** are the rows that keep the end of the hold inside
the recovery region (below).

At run time the shield only indexes the tables. It runs no Taylor predictor and no interval
solver. An input is **admitted** when it lies in the cell's interval and the hold also ends
inside a **recovery region**: an ellipsoid, or a union of ellipsoids, with a proven backup
controller that keeps the state safe and inside the region from then on.

A proposal that is not admitted is moved to the nearest admitted input (an **override**). If no
input is admitted, the shield **refuses** and the episode ends in a safe state.

**For a box of states** (the certified systems' box "estimate ± certified radius", where the
certified radius bounds the estimation error under sensor attack), `lookup.cpp`'s `Table::box`
cuts the box at the table's cell edges into sub-boxes, one per cell it touches. It evaluates every
row of that cell at the sub-box's corners in IEEE binary64 (double precision) and takes the
largest lower and the smallest upper end over all of them; a condition row below 0 at any corner,
or an empty interval at any corner, refuses. The cut points are kept on the stack, and
`corners<N,F>` (compiled for each state dimension N and feature count F) reads each row once for
all corners of a sub-box, with the same operations per corner in the same order. The result is
therefore bit for bit that of the corner-by-corner evaluation `box_general`, which also serves a
box with more than 62 inside edges in a coordinate. The proof pins all three bodies
(`case-b/proof/case_b_proof/hold_application.py`) and states the equivalence there; the table
checks bound the binary64 evaluation error of every row, an underflowing product's included.

## Generating the tables

The tables are generated files: the repository holds none of them. The first command that needs
them builds them from the SysML models and the design files, and later commands reuse them while their
**build key** is unchanged. The build key (`build-key.json`) holds the hashes of everything the
build reads: the SysML models, the design file sections `tables` and `recovery`, the build code,
the native evaluator's source (`lookup.cpp`) and the numerical libraries' versions.

`pipeline.py --stages tables --regenerate tables` (or `--regenerate-tables` for a single run)
rebuilds the tables regardless. The build (`regenerate.py`, function `ensure`) runs in a
throwaway copy of the source with no table files, in four steps:

1. The recovery regions (`case-b/tables/synth_*.py`, from the design file section `recovery`),
   accepted only by their exact checkers
   (`.venv/bin/python -m clarity.taylor_lookup.recovery_region`).
2. The table inputs, `inputs/<model>.json`, from the SysML model, its DSTL companion and the
   design file section `tables` (`table_inputs.py`). For the coupled tanks and the exothermic
   reactor, the inputs include rigorous enclosures (guaranteed bounds) computed from the SysML
   rate equations (the "rows" of these input files are entries of the enclosure, not table rows):
   - the parameters;
   - the scalar rows: per grid interval, enclosures of the model's nonlinear function of one
     state (the tanks' square root of the level, the reactor's rate constant as a function of
     temperature);
   - the acceleration rows: per grid cell, bounds on the second derivative y'' over the whole
     hold, under any input in range.

   The tanks cells at the lowest tank-1 levels get no acceleration row, because there an
   enclosure of the hold reaches the empty tank. A cell without an acceleration row gets one
   always-refusing row.
3. The safety tables (`prepare.py`, through `tools/build_taylor_lookup.py --regenerate-tables`).
4. The recovery rows (`case-b/tables/build_*.py`).

The build takes about 6 minutes on 32 cores (about 9,400 processor-seconds, as measured in the
reference run). `.venv/bin/python tools/build_taylor_lookup.py` rebuilds this machine's native
evaluator and rewrites the file hashes in `manifest.json`.

The coupled-tanks table covers levels from 0.001 to 25 cm on both axes. The physical safety
limits stay 0 and 25 cm, and states outside the table are refused.
