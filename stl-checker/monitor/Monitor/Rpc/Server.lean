import Std.Sync.Mutex
import Std.Async.DNS
import Std.Data.HashMap
import Std.Data.HashSet
import Grpc
import Monitor.STL
import Monitor.Config
import Monitor.Rpc.Messages

/-!
# Monitor-side gRPC service

* Serves `stlmonitor.v1.Registration` (`Register`, `Unregister`).
* For every registered sensor, runs a dedicated thread that dials the sensor,
  calls `stlmonitor.v1.Sensor/Subscribe`, and feeds each `Snapshot` it receives
  into the STL monitor.
* Monitors one formula of the configuration at a time: every period a formula
  is drawn at random according to the weights (`tick`), and the configuration
  can be replaced at runtime (`reload`).

Switching to a different formula starts it with a fresh temporal history (its
past-time operators only see points from the switch on), seeded with the
current value of every signal. Drawing the formula that is already active
changes nothing. Before a switch the outgoing formula reports every verdict it
can still decide; verdicts still waiting for their future window are dropped.

Verdicts of formulas with future operators are delayed until their window has
passed. A clock tick (`flush`) reports them even when no samples arrive.

Snapshots are timestamped on arrival with a monotonic clock (seconds since the
monitor started). Stamping and evaluation happen under one lock, so timestamps
are non-decreasing across all sensors and verdicts are emitted in order.

When a sensor's stream ends or fails, its registration is removed (its signals
keep their last values in the monitor); the sensor must register again.
-/

namespace Monitor.Rpc

open Monitor.STL

/-- A registered sensor. -/
structure SensorEntry where
  id      : String
  address : String
  signals : Std.HashSet String
  /-- Distinguishes this registration from earlier ones with the same id. -/
  gen     : Nat
  /-- Closes the connection to the sensor, once established (used to cancel). -/
  close   : IO.Ref (Option (IO Unit))

structure State where
  entries : Array Config.Entry
  /-- Index into `entries` of the formula being monitored. -/
  active  : Nat
  /-- Monitor for `entries[active]`. -/
  monitor : STL.Monitor
  /-- Latest value of every signal received, whatever the active formula. -/
  values  : Std.HashMap String Float := {}
  rng     : StdGen
  sensors : Std.HashMap String SensorEntry := {}
  /-- Signal name ↦ id of the sensor exporting it. -/
  owners  : Std.HashMap String String := {}
  nextGen : Nat := 0
  /-- `IO.monoNanosNow` at startup; timestamps are relative to it. -/
  t0      : Nat

/-- Where the service reports verdicts and log messages. -/
structure Output where
  verdict : String → IO Unit
  log     : String → IO Unit

structure Service where
  state : Std.Mutex State
  out   : Output

private def jsonNum (x : Float) : String :=
  if x.isNaN then "\"NaN\""
  else if x.isInf then (if x > 0 then "\"Infinity\"" else "\"-Infinity\"")
  else toString x

/-- One JSON object per line:
`{"time":…,"robustness":…,"satisfied":…,"formula":…}`. -/
def verdictJson (v : Verdict) (formula : Nat) : String :=
  s!"\{\"time\":{jsonNum v.time},\"robustness\":{jsonNum v.robustness}," ++
  s!"\"satisfied\":{v.satisfied},\"formula\":{formula}}"

/-- Monitor time: seconds since startup. -/
private def State.clock (st : State) (nowNs : Nat) : Float :=
  (nowNs - st.t0).toFloat / 1e9

/-- Tell the active monitor the clock has reached `t`; return the verdicts
this completes and the index of the formula they belong to. -/
private def State.advance (st : State) (t : Float) : (Array Verdict × Nat) × State :=
  let m := st.monitor
  let st := { st with monitor := default }
  let (m, vs) := m.advance t
  ((vs, st.active), { st with monitor := m })

private def emitAll (out : Output) (vs : Array Verdict) (formula : Nat) : IO Unit :=
  vs.forM fun v => out.verdict (verdictJson v formula)

private def describe (e : Config.Entry) (m : STL.Monitor) : String :=
  if m.horizon == 0 then toString e.formula
  else s!"{e.formula} (verdicts delayed up to {m.horizon}s)"

/-! ## Formula selection -/

/-- Make `entries[idx]` the monitored formula, with a fresh history seeded
with the current signal values. -/
def State.activate (st : State) (idx : Nat) : State :=
  match st.entries[idx]? with
  | some e =>
    match Monitor.create e.formula with
    | .ok m => { st with active := idx, monitor := m.setValues st.values.toArray }
    | .error _ => st  -- unreachable: entries are validated when loaded
  | none => st

/-- Draw a formula index according to the weights. -/
def State.draw (st : State) : Nat × State :=
  let (i, rng) := Config.pickWeighted (st.entries.map (·.weight)) st.rng
  (i, { st with rng })

/-- Create the service and draw the first formula. `entries` must be
validated (`Config.parse`). -/
def Service.create (entries : Array Config.Entry) (out : Output) (seed : Nat) :
    IO Service := do
  let t0 ← IO.monoNanosNow
  -- Placeholder monitor; replaced by `activate` below.
  let some m := (Monitor.create .tt).toOption | throw (IO.userError "unreachable")
  let st : State := { entries, active := 0, monitor := m, rng := mkStdGen seed, t0 }
  let (i, st) := st.draw
  let st := st.activate i
  out.log s!"monitoring formula {i}: {describe entries[i]! st.monitor}"
  return { state := ← Std.Mutex.new st, out }

/-- Report the verdicts that the passage of time has completed. -/
def Service.flush (svc : Service) : IO Unit :=
  svc.state.atomically do
    let now ← IO.monoNanosNow
    let (vs, formula) ← modifyGet fun st => st.advance (st.clock now)
    emitAll svc.out vs formula

/-- Switch to formula `i` of `st`: the outgoing formula first reports what it
can still decide. -/
private def Service.switchTo (svc : Service) (st : State) (i : Nat) : IO State := do
  let ((vs, formula), st) := st.advance (st.clock (← IO.monoNanosNow))
  emitAll svc.out vs formula
  return st.activate i

/-- The periodic switch: draw a formula and activate it if it differs from
the current one. -/
def Service.tick (svc : Service) : IO Unit :=
  svc.state.atomically do
    let (i, st) := (← get).draw
    if i == st.active then set st
    else
      let st ← svc.switchTo st i
      set st
      svc.out.log s!"switched to formula {i}: {describe st.entries[i]! st.monitor}"

/-- Replace the configuration and draw a formula from the new one. -/
def Service.reload (svc : Service) (entries : Array Config.Entry) : IO Unit :=
  svc.state.atomically do
    let (i, st) := (← get).draw
    let st ← svc.switchTo { st with entries } i
    set st
    svc.out.log s!"configuration reloaded ({entries.size} formulas); \
      monitoring formula {i}: {describe entries[i]! st.monitor}"

/-! ## Addresses -/

/-- Split `host:port`. -/
def parseHostPort (address : String) : Except String (String × UInt16) := do
  let parts := address.splitOn ":"
  unless parts.length == 2 do throw s!"address '{address}' is not of the form host:port"
  let host := parts[0]!
  let some port := parts[1]!.toNat? | throw s!"invalid port in '{address}'"
  if host.isEmpty then throw s!"missing host in '{address}'"
  if port == 0 || port > 65535 then throw s!"port out of range in '{address}'"
  return (host, port.toUInt16)

/-- Resolve `host:port` to an IPv4 literal and port. (lean-grpc's h2c dialer
only accepts IPv4 literals.) -/
def resolveIPv4 (address : String) : IO (Except String (String × UInt16)) := do
  match parseHostPort address with
  | .error e => return .error e
  | .ok (host, port) =>
    if (Std.Net.IPv4Addr.ofString host).isSome then return .ok (host, port)
    try
      let addrs ← (Std.Async.DNS.getAddrInfo host "" (some .ipv4)).block
      match addrs.findSome? (fun | .v4 a => some a | .v6 _ => none) with
      | some a => return .ok (toString a, port)
      | none => return .error s!"'{host}' has no IPv4 address"
    catch e => return .error s!"cannot resolve '{host}': {e}"

private def closeConn (close : IO.Ref (Option (IO Unit))) : IO Unit := do
  if let some act ← close.swap none then
    try act catch _ => pure ()

/-- Open an h2c channel to `ip:port`, together with an action that closes it.
(lean-grpc's own TCP transport cannot be closed, so we own the socket.) -/
def dialH2c (ip : String) (port : UInt16) : IO (Grpc.Channel × IO Unit) := do
  let some a := Std.Net.IPv4Addr.ofString ip
    | throw (IO.userError s!"not an IPv4 address: {ip}")
  let sock ← Std.Async.TCP.Socket.Client.mk
  (sock.connect (.v4 { addr := a, port })).block
  let transport : H2.AsyncByteTransport :=
    { H2.tcpTransportAsync sock with close := sock.shutdown }
  let conn ← (H2.Client.connectTransportAsync transport).block
  let addr : Grpc.Resolver.Address := { host := ip, port }
  let ch : Grpc.Channel := {
    host := ip, port
    conn := ← IO.mkRef (some conn)
    connAddr := ← IO.mkRef addr
    lastActivityMs := ← IO.mkRef (← IO.monoMsNow)
    balancer := ← IO.mkRef (Grpc.Balancer.create .pickFirst #[addr]) }
  return (ch, sock.shutdown.block)

/-! ## Streaming helpers -/

/-- Next message on a server stream, or `none` once the stream has ended.
lean-grpc's `recv?` gives up after a fixed number of non-message frames
(e.g. pings) and throws; an idle subscription just keeps waiting. -/
private partial def recvMsg (r : Grpc.Stream.StreamReader) : IO (Option ByteArray) := do
  try r.recv?
  catch e =>
    if toString e == "timeout waiting message" then recvMsg r else throw e

/-- Drop the already-consumed prefix of the stream's receive buffer.
lean-grpc's client reader never trims it, which would make a long-lived
subscription grow without bound. -/
private def trimConsumed (r : Grpc.Stream.StreamReader) : IO Unit := do
  let seen ← r.dataSeen.get
  if seen == 0 then return
  let trimmed ← r.conn.state.modifyGet fun st =>
    match st.getStream r.streamId with
    | some s =>
      if s.dataBuf.size == seen then (true, st.upsertStream { s with dataBuf := .empty })
      else (false, st)
    | none => (false, st)
  if trimmed then r.dataSeen.set 0

/-! ## Monitor updates -/

private inductive ApplyResult where
  | ok (vs : Array Verdict) (formula : Nat)
  | stale
  | error (e : MonitorError)

/-- Timestamp `snap`, feed it to the monitor and emit the verdicts. Returns
`false` if the registration `(id, gen)` is no longer current. -/
def Service.applySnapshot (svc : Service) (id : String) (gen : Nat) (snap : Snapshot) :
    IO Bool := do
  svc.state.atomically do
    let now ← IO.monoNanosNow
    let r : ApplyResult ← modifyGet fun st =>
      match st.sensors[id]? with
      | some e =>
        if e.gen != gen then (.stale, st) else
        -- Only accept signals this sensor declared.
        let samples := snap.samples.filterMap fun s =>
          if e.signals.contains s.signal then some (s.signal, s.value) else none
        let t := st.clock now
        -- Move the monitor and values out of `st` so they are updated in place.
        let m := st.monitor
        let values := st.values
        let st := { st with monitor := default, values := {} }
        let values := samples.foldl (fun vs (n, v) => vs.insert n v) values
        match m.updateMany t samples with
        | .ok (m, vs) => (.ok vs st.active, { st with monitor := m, values })
        | .error err => (.error err, { st with monitor := m, values })
      | none => (.stale, st)
    match r with
    | .ok vs formula => emitAll svc.out vs formula; return true
    | .error e => svc.out.log s!"sensor {id}: {e}"; return true
    | .stale => return false

def Service.isCurrent (svc : Service) (id : String) (gen : Nat) : IO Bool :=
  svc.state.atomically do return ((← get).sensors[id]?.map (·.gen)) == some gen

/-- Remove registration `(id, gen)` if it is still current. -/
private def Service.dropIfCurrent (svc : Service) (id : String) (gen : Nat) : IO Bool :=
  svc.state.atomically do
    let st ← get
    match st.sensors[id]? with
    | some e =>
      if e.gen != gen then return false
      set { st with
        sensors := st.sensors.erase id
        owners := e.signals.fold (fun o n => o.erase n) st.owners }
      return true
    | none => return false

/-- Body of the per-sensor subscription thread. -/
def Service.subscribe (svc : Service) (e : SensorEntry) (ip : String) (port : UInt16) :
    IO Unit := do
  let log := svc.out.log
  try
    let (ch, close) ← dialH2c ip port
    e.close.set (some close)
    -- Unregistered (or replaced) while connecting?
    unless ← svc.isCurrent e.id e.gen do
      closeConn e.close
      return
    let stream ← ch.openStream sensorService "Subscribe"
    stream.writer.send (SubscribeRequest.encode { sensorId := e.id })
    stream.writer.halfClose
    log s!"sensor {e.id}: subscribed at {e.address} ({ip}:{port})"
    let mut live := true
    while live do
      match ← recvMsg stream.reader with
      | some bytes =>
        trimConsumed stream.reader
        match Snapshot.decode bytes with
        | .ok snap => live ← svc.applySnapshot e.id e.gen snap
        | .error err => log s!"sensor {e.id}: undecodable snapshot: {err}"
      | none =>
        let st ← stream.reader.status
        log s!"sensor {e.id}: stream ended (grpc status {st.code.toUInt32} {st.message})"
        live := false
  catch err =>
    log s!"sensor {e.id}: subscription failed: {err}"
  closeConn e.close
  if ← svc.dropIfCurrent e.id e.gen then
    log s!"sensor {e.id}: registration removed"

/-! ## Registration service -/

private def invalid (msg : String) : RegisterResponse × Grpc.Status :=
  ({}, { code := .invalidArgument, message := msg })

def Service.register (svc : Service) (req : RegisterRequest) :
    IO (RegisterResponse × Grpc.Status) := do
  if req.sensorId.isEmpty then return invalid "sensor_id is required"
  if req.signals.isEmpty then return invalid "at least one signal is required"
  let names := req.signals.map (·.name)
  if names.any (·.isEmpty) then return invalid "signal names must be non-empty"
  let nameSet := Std.HashSet.ofArray names
  if nameSet.size != names.size then return invalid "duplicate signal name"
  let (ip, port) ← match ← resolveIPv4 req.address with
    | .ok r => pure r
    | .error e => return invalid e
  let close ← IO.mkRef none
  let r : Except (String × String) (SensorEntry × Option SensorEntry) ← svc.state.atomically do
    let st ← get
    for n in names do
      if let some owner := st.owners[n]? then
        if owner != req.sensorId then return .error (n, owner)
    let old := st.sensors[req.sensorId]?
    let owners := match old with
      | some o => o.signals.fold (fun acc n => acc.erase n) st.owners
      | none => st.owners
    let entry : SensorEntry :=
      { id := req.sensorId, address := req.address, signals := nameSet, gen := st.nextGen, close }
    set { st with
      sensors := st.sensors.insert req.sensorId entry
      owners := names.foldl (fun acc n => acc.insert n req.sensorId) owners
      nextGen := st.nextGen + 1 }
    return .ok (entry, old)
  match r with
  | .error (n, owner) =>
    return ({}, { code := .alreadyExists,
                  message := s!"signal '{n}' is already exported by sensor '{owner}'" })
  | .ok (entry, old) =>
    if let some o := old then
      svc.out.log s!"sensor {o.id}: replaced by new registration"
      closeConn o.close
    svc.out.log s!"sensor {entry.id}: registered at {entry.address} with signals {names}"
    discard <| IO.asTask (prio := .dedicated) (svc.subscribe entry ip port)
    return ({ sensorId := req.sensorId }, .ok)

def Service.unregister (svc : Service) (req : UnregisterRequest) :
    IO (UnregisterResponse × Grpc.Status) := do
  let removed ← svc.state.atomically do
    let st ← get
    match st.sensors[req.sensorId]? with
    | some e =>
      set { st with
        sensors := st.sensors.erase req.sensorId
        owners := e.signals.fold (fun o n => o.erase n) st.owners }
      return some e
    | none => return none
  match removed with
  | some e =>
    closeConn e.close
    svc.out.log s!"sensor {e.id}: unregistered"
    return ({}, .ok)
  | none =>
    return ({}, { code := .notFound, message := s!"no sensor '{req.sensorId}' is registered" })

/-- A gRPC server exposing the Registration service. -/
def Service.grpcServer (svc : Service) : Grpc.Server :=
  let s := Grpc.Server.registerTyped Grpc.Server.empty registrationService "Register"
    RegisterRequest.decode RegisterResponse.encode fun req => do
      try svc.register req
      catch e => return ({}, Grpc.Status.internal (toString e))
  Grpc.Server.registerTyped s registrationService "Unregister"
    UnregisterRequest.decode UnregisterResponse.encode fun req => do
      try svc.unregister req
      catch e => return ({}, Grpc.Status.internal (toString e))

end Monitor.Rpc
