import Proto.Wire

/-!
# Protobuf messages of `stlmonitor.v1`

Hand-written codecs for the messages in `proto/stlmonitor/v1/*.proto`
(lean-grpc's code generator does not yet support `repeated` message fields).
Field numbers must be kept in sync with the `.proto` files.
-/

namespace Monitor.Rpc

open Proto

private def decodeFieldsOf (b : ByteArray) : Except String (Array Wire.Field) :=
  Wire.decodeFields (Bytes.Slice.ofByteArray b)

/-- Append a proto3 string field, omitting the default (empty) value. -/
private def putString (acc : ByteArray) (field : Nat) (s : String) : ByteArray :=
  if s.isEmpty then acc else Wire.encodeString acc field s

private def getString (fs : Array Wire.Field) (field : Nat) : String :=
  (Wire.fieldString? fs field).getD ""

/-! ## registration.proto -/

/-- `stlmonitor.v1.SignalDescriptor` -/
structure SignalDescriptor where
  name        : String := ""
  unit        : String := ""
  description : String := ""
  deriving Inhabited, BEq, Repr

def SignalDescriptor.encode (d : SignalDescriptor) : ByteArray :=
  putString (putString (putString .empty 1 d.name) 2 d.unit) 3 d.description

def SignalDescriptor.decode (b : ByteArray) : Except String SignalDescriptor := do
  let fs ← decodeFieldsOf b
  return { name := getString fs 1, unit := getString fs 2, description := getString fs 3 }

/-- `stlmonitor.v1.RegisterRequest` -/
structure RegisterRequest where
  sensorId : String := ""
  address  : String := ""
  signals  : Array SignalDescriptor := #[]
  deriving Inhabited, BEq, Repr

def RegisterRequest.encode (r : RegisterRequest) : ByteArray :=
  r.signals.foldl (fun acc d => Wire.encodeMessage acc 3 d.encode)
    (putString (putString .empty 1 r.sensorId) 2 r.address)

def RegisterRequest.decode (b : ByteArray) : Except String RegisterRequest := do
  let fs ← decodeFieldsOf b
  return {
    sensorId := getString fs 1
    address := getString fs 2
    signals := ← (Wire.fieldBytesMany fs 3).mapM SignalDescriptor.decode
  }

/-- `stlmonitor.v1.RegisterResponse` -/
structure RegisterResponse where
  sensorId : String := ""
  deriving Inhabited, BEq, Repr

def RegisterResponse.encode (r : RegisterResponse) : ByteArray := putString .empty 1 r.sensorId

def RegisterResponse.decode (b : ByteArray) : Except String RegisterResponse := do
  return { sensorId := getString (← decodeFieldsOf b) 1 }

/-- `stlmonitor.v1.UnregisterRequest` -/
structure UnregisterRequest where
  sensorId : String := ""
  deriving Inhabited, BEq, Repr

def UnregisterRequest.encode (r : UnregisterRequest) : ByteArray := putString .empty 1 r.sensorId

def UnregisterRequest.decode (b : ByteArray) : Except String UnregisterRequest := do
  return { sensorId := getString (← decodeFieldsOf b) 1 }

/-- `stlmonitor.v1.UnregisterResponse` -/
structure UnregisterResponse where
  deriving Inhabited, BEq, Repr

def UnregisterResponse.encode (_ : UnregisterResponse) : ByteArray := .empty

def UnregisterResponse.decode (b : ByteArray) : Except String UnregisterResponse := do
  discard <| decodeFieldsOf b
  return {}

/-! ## sensor.proto -/

/-- `stlmonitor.v1.SubscribeRequest` -/
structure SubscribeRequest where
  sensorId : String := ""
  deriving Inhabited, BEq, Repr

def SubscribeRequest.encode (r : SubscribeRequest) : ByteArray := putString .empty 1 r.sensorId

def SubscribeRequest.decode (b : ByteArray) : Except String SubscribeRequest := do
  return { sensorId := getString (← decodeFieldsOf b) 1 }

/-- `stlmonitor.v1.Sample` -/
structure Sample where
  signal : String := ""
  value  : Float := 0
  deriving Inhabited, Repr

instance : BEq Sample where
  beq a b := a.signal == b.signal && a.value.toBits == b.value.toBits

def Sample.encode (s : Sample) : ByteArray :=
  let acc := putString .empty 1 s.signal
  if s.value.toBits == 0 then acc else Wire.encodeDouble acc 2 s.value

def Sample.decode (b : ByteArray) : Except String Sample := do
  let fs ← decodeFieldsOf b
  return { signal := getString fs 1, value := (Wire.fieldDouble? fs 2).getD 0 }

/-- `stlmonitor.v1.Snapshot` -/
structure Snapshot where
  samples : Array Sample := #[]
  deriving Inhabited, BEq, Repr

def Snapshot.encode (s : Snapshot) : ByteArray :=
  s.samples.foldl (fun acc x => Wire.encodeMessage acc 1 x.encode) .empty

def Snapshot.decode (b : ByteArray) : Except String Snapshot := do
  let fs ← decodeFieldsOf b
  return { samples := ← (Wire.fieldBytesMany fs 1).mapM Sample.decode }

/-- Fully qualified service names, as used in gRPC paths. -/
def registrationService : String := "stlmonitor.v1.Registration"
def sensorService : String := "stlmonitor.v1.Sensor"

end Monitor.Rpc
