import Monitor
import Std.Async.Signal

open Monitor.STL Monitor.Rpc

def usage : String := "\
usage: stl-monitor --listen-address HOST:PORT --configuration-file PATH --period SECONDS

Serves the stlmonitor.v1.Registration gRPC service (plaintext h2c) on
HOST:PORT, subscribes to every sensor that registers, and evaluates one of
the configured STL formulas each time a snapshot arrives (verdicts of
formulas with future operators are reported once their window has passed).

  --listen-address HOST:PORT   address to listen on, e.g. 0.0.0.0:50051
  --configuration-file PATH    YAML list of {formula, weight} entries
  --period SECONDS             how often to draw the monitored formula
                               (weighted at random), e.g. 30 or 0.5

Verdicts are printed to stdout as JSON lines; logs go to stderr.
SIGHUP re-reads the configuration file (an invalid file is reported and the
current configuration kept). SIGTERM and SIGINT exit.
"

structure Args where
  listen : Option String := none
  config : Option String := none
  period : Option String := none

partial def parseArgs : List String → Args → Except String Args
  | [], a => .ok a
  | arg :: rest, a =>
    -- Accept both `--flag value` and `--flag=value`.
    let (flag, inline?) := match arg.splitOn "=" with
      | f :: v :: vs => (f, some ("=".intercalate (v :: vs)))
      | _ => (arg, none)
    let (value?, rest) := match inline?, rest with
      | some v, rest => (some v, rest)
      | none, v :: rest => (some v, rest)
      | none, [] => (none, [])
    match flag, value? with
    | "--listen-address", some v => parseArgs rest { a with listen := some v }
    | "--configuration-file", some v => parseArgs rest { a with config := some v }
    | "--period", some v => parseArgs rest { a with period := some v }
    | "--listen-address", none | "--configuration-file", none | "--period", none =>
      .error s!"{flag} needs a value"
    | _, _ => .error s!"unexpected argument: {arg}"

/-- A period in seconds: a positive decimal number, at least a millisecond. -/
def parsePeriod (s : String) : Except String Float := do
  match Parse.tokenize s with
  | .ok #[.num p] =>
    if p ≥ 0.001 && !p.isInf then return p
    throw s!"period must be at least 0.001 seconds: {s}"
  | _ => throw s!"invalid period (seconds): {s}"

/-- Every `period`, draw the monitored formula. Deadlines are fixed multiples
of the period from the start, so sleeping does not accumulate drift; missed
deadlines are skipped. -/
partial def switcher (svc : Service) (periodNs start k : Nat) : IO Unit := do
  let target := start + k * periodNs
  let now ← IO.monoNanosNow
  if target > now then
    IO.sleep ((target - now + 999999) / 1000000).toUInt32
  svc.tick
  let now ← IO.monoNanosNow
  switcher svc periodNs start (max (k + 1) ((now - start) / periodNs + 1))

/-- Every 100 ms, report delayed verdicts whose windows have passed, even if
no sample arrives to trigger it. -/
partial def flusher (svc : Service) : IO Unit := do
  IO.sleep 100
  svc.flush
  flusher svc

/-- Reload the configuration on every SIGHUP. -/
partial def onHangup (svc : Service) (path : String) (waiter : Std.Async.Signal.Waiter)
    (next : Std.Async.AsyncTask Int) : IO Unit := do
  discard next.block
  -- Ask for the next signal before reloading, so one arriving meanwhile is kept.
  let next ← waiter.wait
  match ← Monitor.Config.load path with
  | .ok entries => svc.reload entries
  | .error e => svc.out.log s!"configuration reload failed, keeping the current one: {e}"
  onHangup svc path waiter next

def main (argv : List String) : IO UInt32 := do
  if argv.contains "--help" || argv.contains "-h" then
    IO.print usage; return 0
  let fail (msg : String) : IO UInt32 := do IO.eprintln s!"{msg}\n\n{usage}"; return 2
  let args ← match parseArgs argv {} with
    | .ok a => pure a
    | .error e => return ← fail e
  let (some listen, some path, some periodStr) := (args.listen, args.config, args.period)
    | fail "--listen-address, --configuration-file and --period are all required"
  let period ← match parsePeriod periodStr with
    | .ok p => pure p
    | .error e => return ← fail e
  let (host, port) ← match ← resolveIPv4 listen with
    | .ok hp => pure hp
    | .error e => return ← fail s!"--listen-address: {e}"
  let entries ← match ← Monitor.Config.load path with
    | .ok es => pure es
    | .error e => IO.eprintln e; return 2

  let stdout ← IO.getStdout
  let stderr ← IO.getStderr
  let out : Output := {
    verdict := fun line => do stdout.putStrLn line; stdout.flush
    log := fun line => do stderr.putStrLn line; stderr.flush }
  for h : i in [0:entries.size] do
    out.log s!"formula {i} (weight {entries[i].weight}): {entries[i].formula}"
  let seed := (← IO.getRandomBytes 8).foldl (fun n b => n * 256 + b.toNat) 0
  let svc ← Service.create entries out seed

  -- Install signal handlers before serving (a waiter listens from its first `wait`).
  let hup ← Std.Async.Signal.Waiter.mk .sighup (repeating := true)
  let hupNext ← hup.wait
  discard <| IO.asTask (prio := .dedicated) (onHangup svc path hup hupNext)
  for sig in [Std.Async.Signal.sigterm, .sigint] do
    let w ← Std.Async.Signal.Waiter.mk sig (repeating := false)
    let t ← w.wait
    discard <| IO.asTask (prio := .dedicated) do
      discard t.block
      out.log "exiting on signal"
      IO.Process.exit (α := Unit) 0

  let periodNs := (period * 1e9).toUInt64.toNat
  discard <| IO.asTask (prio := .dedicated) do
    switcher svc periodNs (← IO.monoNanosNow) 1
  discard <| IO.asTask (prio := .dedicated) (flusher svc)

  -- lean-grpc announces the listener on stdout; keep stdout for verdicts only.
  discard <| IO.setStdout stderr
  out.log s!"listening on {host}:{port}"
  Grpc.Server.serveH2c svc.grpcServer { host, port }
  return 0
