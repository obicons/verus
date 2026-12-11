import Monitor.Rpc.Messages

/-! Round-trip tests for the hand-written protobuf codecs. -/

open Monitor.Rpc

namespace MonitorTest.Rpc

def check {α} [BEq α] (name : String) (x : α) (enc : α → ByteArray)
    (dec : ByteArray → Except String α) : IO Nat := do
  match dec (enc x) with
  | .ok y => if y == x then return 0 else IO.eprintln s!"FAIL codec {name}: mismatch"; return 1
  | .error e => IO.eprintln s!"FAIL codec {name}: {e}"; return 1

/-- Bytes produced by the reference protobuf implementation (Python `protobuf`)
for `Snapshot{samples: [{signal: "speed", value: 12.5}, {signal: "brake"}]}`. -/
def pythonSnapshot : ByteArray :=
  ⟨#[0x0a, 0x10, 0x0a, 0x05, 0x73, 0x70, 0x65, 0x65, 0x64, 0x11, 0x00, 0x00, 0x00, 0x00,
     0x00, 0x00, 0x29, 0x40, 0x0a, 0x07, 0x0a, 0x05, 0x62, 0x72, 0x61, 0x6b, 0x65]⟩

def run : IO Nat := do
  let mut fails := 0
  fails := fails + (← check "RegisterRequest"
    { sensorId := "car-1", address := "10.0.0.7:50051",
      signals := #[{ name := "speed", unit := "m/s" }, { name := "brake", description := "pedal" }] }
    RegisterRequest.encode RegisterRequest.decode)
  fails := fails + (← check "RegisterRequest (empty)" {} RegisterRequest.encode RegisterRequest.decode)
  fails := fails + (← check "RegisterResponse" { sensorId := "x" } RegisterResponse.encode RegisterResponse.decode)
  fails := fails + (← check "UnregisterRequest" { sensorId := "x" } UnregisterRequest.encode UnregisterRequest.decode)
  fails := fails + (← check "SubscribeRequest" { sensorId := "x" } SubscribeRequest.encode SubscribeRequest.decode)
  fails := fails + (← check "Snapshot"
    { samples := #[{ signal := "a", value := -1.25 }, { signal := "b", value := 0 },
                   { signal := "c", value := 1e300 }] }
    Snapshot.encode Snapshot.decode)
  match Snapshot.decode pythonSnapshot with
  | .ok s =>
    unless s == { samples := #[{ signal := "speed", value := 12.5 }, { signal := "brake" }] } do
      IO.eprintln "FAIL codec: python snapshot decoded wrongly"; fails := fails + 1
    unless s.encode == pythonSnapshot do
      IO.eprintln "FAIL codec: snapshot encoding differs from python"; fails := fails + 1
  | .error e => IO.eprintln s!"FAIL codec: python snapshot: {e}"; fails := fails + 1
  return fails

end MonitorTest.Rpc
