# monitor

## `Monitor.STL` — online Signal Temporal Logic monitoring

Feed samples `(time, signal name, value)` one at a time; each sample is
evaluated against the most recent value of every other signal (zero-order
hold). Past-time formulas yield a robustness verdict immediately; formulas
with (bounded) future operators yield it once their window has passed.

```lean
import Monitor.STL
open Monitor.STL

-- "If the brake is pressed, speed was below 5 at some point in the last 2 s."
def φ : Formula := .implies (.gt "brake" 0.5) (.once (.upTo 2) (.lt "speed" 5))

def demo : Except MonitorError (Option Verdict) := do
  let m ← Monitor.create φ
  let (m, _) ← m.update 0.0 "speed" 3.0   -- none: "brake" has no value yet
  let (m, _) ← m.update 0.5 "brake" 0.0
  let (_, v) ← m.update 1.0 "brake" 1.0
  return v                                -- some ⟨1.0, 2.0⟩ (satisfied, ρ = 2)
```

Supported operators: `tt`, `ff`, predicates over arithmetic expressions
(`lt/le/gt/ge`), `not`, `and`, `or`, `implies`, `prev`. The past-time temporal
operators are `once`, `historically` and `since`. The future-time ones are
`eventually`, `always` and `until`. All take intervals `[lo, hi]`.

* Past-time `hi` may be `∞`.
* Future-time `hi` must be finite, except for a top-level `G φ`, which means
  "check φ at every point".

See `Monitor/STL/Online.lean` for the exact semantics.

Each update costs amortized `O(|φ|)`; memory per temporal operator is bounded
by the number of samples in its window. `update` returns every verdict that
became available, and `advance t` releases delayed verdicts once the clock
reaches `t`.

### Formula syntax (`Monitor.STL.Parse`)

```
G ((x > 0) -> F[0,20] (x < 0))               # ASCII
□[0, ∞] (x > 0 → ◇[0, 20] x < 0)             # what Formula.toString prints
brake > 0.5 -> once[0, 2] speed < 5
```

Operators, loosest first:
* `->`/`→`, right associative.
* `||`/`∨`/`or`.
* `&&`/`∧`/`and`.
* `since[a,b]`/`S[a,b]` and `until[a,b]`/`U[a,b]`, left associative.
* The prefix operators: `!`/`¬`/`not`, `prev`/`⊖`, `once[a,b]`/`◇⁻[a,b]`,
  `historically[a,b]`/`□⁻[a,b]`, `F[a,b]`/`eventually[a,b]`/`◇[a,b]` and
  `G[a,b]`/`always[a,b]`/`□[a,b]`.

Intervals are optional (default `[0, inf]`). Comparisons `< <= > >= ≤ ≥` work
between expressions over signals and numbers, using `+ - * |e|`. `#` starts
a comment. `S U F G` are reserved and cannot be signal names.

## gRPC protocols (`proto/stlmonitor/v1/`)

* `registration.proto`: `Registration` service, **served by the monitor**.
  Sensors call `Register(sensor_id, address, signals)` (and `Unregister`).
  `address` is a plaintext `host:port`, and the host must resolve to IPv4.
  Signal names are global across sensors, and registering the same
  `sensor_id` again replaces the old registration.
* `sensor.proto`: `Sensor` service, **served by each sensor**. After a
  registration the monitor dials `address` and calls `Subscribe`, a
  server-streaming RPC of `Snapshot`s. A snapshot is the samples taken
  together. The **monitor timestamps each snapshot on arrival**, so each
  one becomes one trace point.

If a sensor's stream ends or fails, its registration is removed. Its signals
keep their last values, and the sensor must register again.

## Demo

`demo/` runs the monitor with one random Python sensor in Docker; see
[demo/README.md](demo/README.md).

## Running the monitor

```
stl-monitor --listen-address HOST:PORT --configuration-file PATH --period SECONDS
```

* `--listen-address`: where to serve the Registration service, e.g.
  `0.0.0.0:50051`. A hostname is resolved to IPv4.
* `--configuration-file`: a YAML list of formulas with weights:

  ```yaml
  - formula: brake > 0.5 -> once[0, 2] speed < 5
    weight: 3
  - formula: "historically[0, 10] speed >= 0"
    weight: 4
  ```

  Weights are non-negative numbers, and at least one must be positive. A
  formula that YAML would not read as a plain string needs quotes: one
  starting with `|`, or containing `: ` or ` #`.
* `--period`: every `SECONDS` (fractions allowed, at least 0.001), the monitor
  draws the formula to monitor at random, with probability
  `weight / Σ weights`. With the weights above, the first formula is
  monitored about 3/7 of the time.

Switching to a different formula starts it with a fresh history: its
past-time operators only see points from the switch on. It is seeded with the
latest value of every signal. Drawing the formula that is already active
changes nothing. Before a switch, the outgoing formula reports every verdict
it can still decide. Verdicts still waiting for a future window are dropped,
so with future operators keep the period well above the formula's horizon
(logged at activation).

Signals:
* **SIGHUP** re-reads the configuration file and immediately draws a formula
  from the new one. If the file is invalid, the error is logged and the
  current configuration stays in force.
* **SIGTERM** and **SIGINT** exit.

Everything builds in Docker; nothing needs to be installed on the host.

```
docker build -f docker/Dockerfile -t stl-monitor .     # builds and runs `lake test`
docker run --rm -p 50051:50051 -v "$PWD/config.yaml:/etc/stl/config.yaml:ro" stl-monitor \
  --listen-address 0.0.0.0:50051 --configuration-file /etc/stl/config.yaml --period 30
docker kill --signal HUP <container>                   # reload the configuration
```

Note: editors that save by replacing the file can break a single-file bind
mount. To edit the configuration in place, mount its directory instead.

Verdicts go to stdout as JSON lines, and logs go to stderr:

```
{"time":1.371143,"robustness":2.000000,"satisfied":true,"formula":0}
```

* `time`: the time of the point the verdict is about, in seconds since the
  monitor started, on a monotonic clock. Verdicts come out in time order,
  delayed by up to the formula's horizon if it has future operators.
* `formula`: the index of the evaluated formula in the configuration file
  (as of the last load).
* Infinite robustness prints as `"Infinity"`/`"-Infinity"`.

## Tests

```
docker build -f docker/Dockerfile .   # unit tests: STL vs. brute-force reference, parser
                                      # round-trips, protobuf codecs, configuration
                                      # parsing, weighted selection
test/integration/run.sh               # monitor + Python gRPC sensors in Docker:
                                      # registration, verdicts, SIGHUP reload,
                                      # SIGTERM, weighted switching
```

`lake exe stl_bench` (inside the build image) measures STL throughput.

## Dependencies

* [lean-grpc](https://github.com/RileyBetts/lean-grpc) v1.7.0: gRPC.
* [L4YAML](https://github.com/nasa-jpl/L4YAML), pinned to a commit on
  `main` (the first one on Lean 4.36): YAML. Only `L4YAML.Schema.*` is
  imported, from `Monitor/Config/Yaml.lean`. Lake still fetches its declared
  dependencies (doc-gen4 and others) but doesn't build them.

## Notes on lean-grpc (v1.7.0)

The monitor works around these limits in `Monitor/Rpc/Server.lean`:

* The h2c dialer silently connects to 127.0.0.1 for any host that isn't an
  IPv4 literal, so the monitor resolves addresses itself at registration.
* Its TCP transport cannot be closed, so the monitor owns the socket.
* The client stream reader never trims its receive buffer, so the monitor
  trims it after each message. Without this, a long-lived subscription
  would grow without bound.
* Codegen doesn't support `repeated` message fields, so the codecs in
  `Monitor/Rpc/Messages.lean` are hand-written and must be kept in sync
  with the `.proto` files.
