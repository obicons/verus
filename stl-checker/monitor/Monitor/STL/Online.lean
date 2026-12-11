import Std.Data.HashMap
import Monitor.STL.Deque
import Monitor.STL.Formula
import Monitor.STL.Window

/-!
# Online STL monitor

## Semantics

The monitor consumes a stream of samples `(t, name, value)` with
non-decreasing timestamps. Between samples, every signal holds its most
recently recorded value (zero-order hold). Each accepted sample creates a
*trace point* at time `t` at which all signals have a value, and the formula
is evaluated at every point.

Temporal operators quantify over trace points (discrete-time semantics with
real-valued timestamps). For points `j` and `i`, `i` is "within `[a, b]`" of
`j` iff `a ≤ t_j - t_i ≤ b` (past operators, `i ≤ j`) or `a ≤ t_i - t_j ≤ b`
(future operators, `i ≥ j`).

Verdicts are quantitative (robustness):

* `pred l ≤ r`, `pred l < r` ↦ `r - l`;  `pred l ≥ r`, `pred l > r` ↦ `l - r`
* `¬φ` ↦ `-ρ(φ)`, `φ ∧ ψ` ↦ `min`, `φ ∨ ψ` ↦ `max`, `⊤` ↦ `+∞`, `⊥` ↦ `-∞`
* `φ S_[a,b] ψ` at `j` ↦ `max_{i within [a,b]} min(ρ(ψ,i), min_{i<k≤j} ρ(φ,k))`
* `φ U_[a,b] ψ` at `j` ↦ `max_{i within [a,b]} min(ρ(ψ,i), min_{j≤k<i} ρ(φ,k))`
* `◇⁻_I φ = ⊤ S_I φ`, `□⁻_I φ = ¬◇⁻_I ¬φ`, `◇_I φ = ⊤ U_I φ`, `□_I φ = ¬◇_I ¬φ`
* `⊖φ` ↦ `ρ(φ)` at the previous point (`-∞` at the first point)
* the maximum over no points is `-∞` (and the minimum `+∞`)

A positive robustness means the formula is satisfied, a negative one that it
is violated; `satisfied` reports `ρ ≥ 0` (so the strict/non-strict distinction
only matters at the exact boundary `ρ = 0`).

## Verdict timing

Without future operators, the verdict for a point is produced when the point
is created. With them, it is produced once every point in the future windows
it depends on is known: when a later sample shows the window has passed, or
when `advance` declares that the clock has (no sample will have an earlier
time). Verdicts always come out in point order, each exactly once. A top-level
`G φ` with interval `[0, ∞]` is taken to mean "check `φ` at every point": the
verdicts are those of `φ`.

## Complexity

Each trace point costs amortized `O(|φ|)` time: past operators use monotone
sliding-window deques, future ones (`U`, and through it `◇`, `□`) a two-stack
sliding-window aggregation. Memory per operator is bounded by the number of
points in its window. Subformulas without future operators are evaluated
without buffering.

Before every signal mentioned by the formula has received a value, samples
are recorded but no trace point is created.
-/

namespace Monitor.STL

/-! ## Compiled representation -/

/-- An expression with signal names resolved to indices. -/
inductive CExpr where
  | sig   (i : Nat)
  | const (c : Float)
  | add   (a b : CExpr)
  | sub   (a b : CExpr)
  | mul   (a b : CExpr)
  | neg   (a : CExpr)
  | abs   (a : CExpr)
  deriving Inhabited

def CExpr.eval (vals : FloatArray) : CExpr → Float
  | sig i   => vals[i]!
  | const c => c
  | add a b => a.eval vals + b.eval vals
  | sub a b => a.eval vals - b.eval vals
  | mul a b => a.eval vals * b.eval vals
  | neg a   => -(a.eval vals)
  | abs a   => (a.eval vals).abs

/-- Outputs of the two operands of a binary node that are waiting for the
other operand's output at the same point. -/
structure Pair where
  l : Deque Out := {}
  r : Deque Out := {}
  deriving Inhabited

namespace Pair

private partial def matchUp (l r : Deque Out) (acc : Array (Out × Out)) :
    Deque Out × Deque Out × Array (Out × Out) :=
  match l.front?, r.front? with
  | some x, some y => matchUp l.popFront r.popFront (acc.push (x, y))
  | _, _ => (l, r, acc)

/-- Feed new outputs of both operands; return the points at which both are
now known. (Operands produce every point exactly once, in order.) -/
def feed (p : Pair) (ls rs : Array Out) : Pair × Array (Out × Out) :=
  let { l, r } := p
  if l.isEmpty && r.isEmpty && ls.size == rs.size then
    -- Common case (both operands in step): no buffering.
    (⟨l, r⟩, ls.zip rs)
  else
    let l := ls.foldl Deque.pushBack l
    let r := rs.foldl Deque.pushBack r
    let (l, r, out) := matchUp l r #[]
    (⟨l, r⟩, out)

end Pair

/-- A node of the compiled formula tree. Children always have smaller indices
than their parents. -/
inductive Node where
  | const (v : Float)
  | pred  (e : CExpr)
  | neg   (i : Nat)
  | and   (i j : Nat) (q : Pair)
  | or    (i j : Nat) (q : Pair)
  | prev  (i : Nat) (last : Float)
  | since (i j : Nat) (q : Pair) (st : SinceState)
  | «until» (i j : Nat) (q : Pair) (st : UntilState)
  deriving Inhabited

/-! ## Compilation -/

private structure CompileState where
  sigIndex : Std.HashMap String Nat := {}
  sigNames : Array String := #[]
  nodes    : Array Node := #[]

private abbrev CompileM := StateM CompileState

private def internSig (name : String) : CompileM Nat := do
  let s ← get
  match s.sigIndex[name]? with
  | some i => return i
  | none =>
    let i := s.sigNames.size
    set { s with sigIndex := s.sigIndex.insert name i, sigNames := s.sigNames.push name }
    return i

private def compileExpr : Expr → CompileM CExpr
  | .sig n   => return .sig (← internSig n)
  | .const c => return .const c
  | .add a b => return .add (← compileExpr a) (← compileExpr b)
  | .sub a b => return .sub (← compileExpr a) (← compileExpr b)
  | .mul a b => return .mul (← compileExpr a) (← compileExpr b)
  | .neg a   => return .neg (← compileExpr a)
  | .abs a   => return .abs (← compileExpr a)

private def emit (n : Node) : CompileM Nat :=
  modifyGet fun s => (s.nodes.size, { s with nodes := s.nodes.push n })

private def compileFormula : Formula → CompileM Nat
  | .tt => emit (.const Float.inf)
  | .ff => emit (.const (-Float.inf))
  | .pred l op r => do
    let l ← compileExpr l
    let r ← compileExpr r
    match op with
    | .lt | .le => emit (.pred (.sub r l))
    | .gt | .ge => emit (.pred (.sub l r))
  | .not φ => do emit (.neg (← compileFormula φ))
  | .and φ ψ => do
    let i ← compileFormula φ
    emit (.and i (← compileFormula ψ) {})
  | .or φ ψ => do
    let i ← compileFormula φ
    emit (.or i (← compileFormula ψ) {})
  | .implies φ ψ => do
    let i ← emit (.neg (← compileFormula φ))
    emit (.or i (← compileFormula ψ) {})
  | .prev φ => do emit (.prev (← compileFormula φ) (-Float.inf))
  | .since I φ ψ => do
    let i ← compileFormula φ
    let j ← compileFormula ψ
    emit (.since i j {} { a := I.lo, b := I.hi })
  | .once I φ => do
    let i ← emit (.const Float.inf)
    let j ← compileFormula φ
    emit (.since i j {} { a := I.lo, b := I.hi })
  | .historically I φ => do
    let i ← emit (.const Float.inf)
    let j ← emit (.neg (← compileFormula φ))
    let k ← emit (.since i j {} { a := I.lo, b := I.hi })
    emit (.neg k)
  | .until I φ ψ => do
    let i ← compileFormula φ
    let j ← compileFormula ψ
    emit (.until i j {} { a := I.lo, b := I.hi })
  | .eventually I φ => do
    let i ← emit (.const Float.inf)
    let j ← compileFormula φ
    emit (.until i j {} { a := I.lo, b := I.hi })
  | .always I φ => do
    let i ← emit (.const Float.inf)
    let j ← emit (.neg (← compileFormula φ))
    let k ← emit (.until i j {} { a := I.lo, b := I.hi })
    emit (.neg k)

/-! ## The monitor -/

/-- The result of evaluating the formula at a trace point. -/
structure Verdict where
  /-- Time of the point the verdict is about. -/
  time       : Float
  robustness : Float
  deriving Repr, Inhabited

def Verdict.satisfied (v : Verdict) : Bool := v.robustness ≥ 0

instance : ToString Verdict where
  toString v := s!"t={v.time}: {if v.satisfied then "SAT" else "VIOLATED"} (ρ = {v.robustness})"

inductive MonitorError where
  | outOfOrder (last t : Float)
  | malformedFormula
  | unboundedFuture
  deriving Repr

instance : ToString MonitorError where
  toString
    | .outOfOrder last t => s!"sample at time {t} arrived after time {last}"
    | .malformedFormula => "formula contains an interval with lo < 0 or lo > hi"
    | .unboundedFuture =>
      "future operators (F, G, U) need a bounded interval, except a top-level G"

/-- If `φ` is `G φ'` with the interval `[0, ∞]`, return `φ'`. -/
def Formula.topLevelAlways? : Formula → Option Formula
  | .always I φ => if I.lo == 0 && I.hi == Float.inf then some φ else none
  | _ => none

/-- Online monitor for a fixed STL formula. Use it linearly (do not keep old
copies around) so that updates happen in place. -/
structure Monitor where
  formula    : Formula
  /-- The formula actually evaluated at every point (`formula` without a
  top-level unbounded `G`). -/
  body       : Formula
  sigIndex   : Std.HashMap String Nat
  sigNames   : Array String
  sigVals    : FloatArray
  defined    : Array Bool
  numDefined : Nat
  nodes      : Array Node
  /-- `sync[k]`: node `k` has no future operator below it. -/
  sync       : Array Bool
  /-- Robustness of the synchronous nodes at the latest point. -/
  vals       : FloatArray
  /-- No future point will have a time below `frontier`. -/
  frontier   : Float
  numPoints  : Nat
  deriving Inhabited

/-- Which nodes have no future operator below them. -/
private def computeSync (nodes : Array Node) : Array Bool :=
  nodes.foldl (init := #[]) fun sync node =>
    sync.push <| match node with
      | .const _ | .pred _ => true
      | .neg i | .prev i _ => sync[i]!
      | .and i j _ | .or i j _ | .since i j _ _ => sync[i]! && sync[j]!
      | .«until» .. => false

namespace Monitor

/-- Build a monitor for `φ`.

A top-level `G φ'` (interval `[0, ∞]`) means "check `φ'` at every point": the
monitor reports the robustness of `φ'` at each point, and `G φ'` holds as long
as no verdict is a violation. Every other future operator needs a finite
upper bound. -/
def create (φ : Formula) : Except MonitorError Monitor := do
  unless φ.wellFormed do throw .malformedFormula
  let body := φ.topLevelAlways?.getD φ
  if body.horizon == Float.inf then throw .unboundedFuture
  let (_, s) := (compileFormula body).run {}
  let n := s.sigNames.size
  return {
    formula := φ
    body
    sigIndex := s.sigIndex
    sigNames := s.sigNames
    sigVals := ⟨.replicate n 0⟩
    defined := .replicate n false
    numDefined := 0
    nodes := s.nodes
    sync := computeSync s.nodes
    vals := ⟨.replicate s.nodes.size 0⟩
    frontier := -Float.inf
    numPoints := 0
  }

/-- Names of the signals the formula depends on. -/
def signals (m : Monitor) : Array String := m.sigNames

/-- Longest delay between a point and its verdict (`0` for past-time formulas). -/
def horizon (m : Monitor) : Float := m.body.horizon

/-- Whether every signal has received at least one sample. -/
def ready (m : Monitor) : Bool := m.numDefined == m.sigNames.size

/-- Value of a node with no future operator below it ("synchronous"): it has
exactly one output per point, available at once, kept in `vals`. -/
private def syncValue (sig : FloatArray) (t : Float) (vals : FloatArray) :
    Node → Node × Float
  | node@(.const c) => (node, c)
  | node@(.pred e) => (node, e.eval sig)
  | node@(.neg i) => (node, -vals[i]!)
  | node@(.and i j _) => (node, min vals[i]! vals[j]!)
  | node@(.or i j _) => (node, max vals[i]! vals[j]!)
  | .prev i last => (.prev i vals[i]!, last)
  | .since i j q st =>
    let (st, v) := st.step t vals[i]! vals[j]!
    (.since i j q st, v)
  | node@(.«until» ..) => (node, 0)  -- never synchronous

/-- Outputs of a node with a future operator below it ("asynchronous"), given
the outputs of its children in this step (`child`). -/
private def asyncOutputs (sig : FloatArray) (pt? : Option (Nat × Float)) (frontier : Float)
    (child : Nat → Array Out) : Node → Node × Array Out
  | node@(.const c) => (node, match pt? with | some (idx, t) => #[⟨idx, t, c⟩] | none => #[])
  | node@(.pred e) =>
    (node, match pt? with | some (idx, t) => #[⟨idx, t, e.eval sig⟩] | none => #[])
  | node@(.neg i) => (node, (child i).map fun o => { o with v := -o.v })
  | .and i j q =>
    let (q, ps) := q.feed (child i) (child j)
    (.and i j q, ps.map fun (x, y) => { x with v := min x.v y.v })
  | .or i j q =>
    let (q, ps) := q.feed (child i) (child j)
    (.or i j q, ps.map fun (x, y) => { x with v := max x.v y.v })
  | .prev i last =>
    let (last, out) := (child i).foldl (init := (last, #[])) fun (last, out) o =>
      (o.v, out.push { o with v := last })
    (.prev i last, out)
  | .since i j q st =>
    let (q, ps) := q.feed (child i) (child j)
    let (st, out) := ps.foldl (init := (st, #[])) fun (st, out) (x, y) =>
      let (st, v) := st.step x.t x.v y.v
      (st, out.push { x with v })
    (.since i j q st, out)
  | .«until» i j q st =>
    let st := match pt? with
      | some (idx, t) => st.notePoint idx t
      | none => st
    let (q, ps) := q.feed (child i) (child j)
    let st := ps.foldl (init := st) fun st (x, y) =>
      st.push ⟨x.idx, x.t, x.v, y.v⟩
    let (st, out) := st.drain frontier
    (.«until» i j q st, out)

/-- Run nodes `k, k+1, …` for one step: a new point `pt?` (index, time) and/or
an advanced `frontier`. Synchronous nodes write `vals`; asynchronous ones
append their outputs to `outs` (synchronous ones append `#[]`). -/
private partial def runNodes (sig : FloatArray) (pt? : Option (Nat × Float))
    (frontier : Float) (sync : Array Bool) (k : Nat)
    (nodes : Array Node) (vals : FloatArray) (outs : Array (Array Out)) :
    Array Node × FloatArray × Array (Array Out) :=
  if h : k < nodes.size then
    -- Take the node out of the array so its state is uniquely owned.
    let node := nodes[k]
    let nodes := nodes.set k default
    if sync[k]! then
      match pt? with
      | some (_, t) =>
        let (node, v) := syncValue sig t vals node
        runNodes sig pt? frontier sync (k + 1) (nodes.set! k node) (vals.set! k v) (outs.push #[])
      | none =>
        runNodes sig pt? frontier sync (k + 1) (nodes.set! k node) vals (outs.push #[])
    else
      let child (c : Nat) : Array Out :=
        if sync[c]! then
          match pt? with
          | some (idx, t) => #[⟨idx, t, vals[c]!⟩]
          | none => #[]
        else outs[c]!
      let (node, out) := asyncOutputs sig pt? frontier child node
      runNodes sig pt? frontier sync (k + 1) (nodes.set! k node) vals (outs.push out)
  else (nodes, vals, outs)

/-- Fast path for formulas without future operators (every node synchronous):
evaluate nodes `k, k+1, …` at a new point at time `t`. -/
private partial def runAllSync (sig : FloatArray) (t : Float) (k : Nat)
    (nodes : Array Node) (vals : FloatArray) : Array Node × FloatArray :=
  if h : k < nodes.size then
    match nodes[k] with
    | .const c => runAllSync sig t (k + 1) nodes (vals.set! k c)
    | .pred e => runAllSync sig t (k + 1) nodes (vals.set! k (e.eval sig))
    | .neg i => runAllSync sig t (k + 1) nodes (vals.set! k (-vals[i]!))
    | .and i j _ => runAllSync sig t (k + 1) nodes (vals.set! k (min vals[i]! vals[j]!))
    | .or i j _ => runAllSync sig t (k + 1) nodes (vals.set! k (max vals[i]! vals[j]!))
    | .prev i last =>
      runAllSync sig t (k + 1) (nodes.set k (.prev i vals[i]!)) (vals.set! k last)
    | .since i j q st =>
      -- Take the node out of the array so its state is uniquely owned.
      let nodes := nodes.set k default
      let (st, v) := st.step t vals[i]! vals[j]!
      runAllSync sig t (k + 1) (nodes.set! k (.since i j q st)) (vals.set! k v)
    | .«until» .. => runAllSync sig t (k + 1) nodes vals  -- unreachable
  else (nodes, vals)

/-- Run one step of the node tree. -/
private def step (m : Monitor) (pt? : Option Float) : Monitor × Array Verdict :=
  let root := m.nodes.size - 1
  if m.sync[root]! then
    -- No future operators: one verdict per point, at once.
    match pt? with
    | some t =>
      let nodes := m.nodes
      let vals := m.vals
      let m := { m with nodes := #[], vals := .empty }
      let (nodes, vals) := runAllSync m.sigVals t 0 nodes vals
      ({ m with nodes, vals, numPoints := m.numPoints + 1 },
       #[{ time := t, robustness := vals[root]! }])
    | none => (m, #[])
  else
  let nodes := m.nodes
  let vals := m.vals
  -- Drop `m`'s references so the arrays are uniquely owned and mutated in place.
  let m := { m with nodes := #[], vals := .empty }
  let (pt?, numPoints) := match pt? with
    | some t => (some (m.numPoints, t), m.numPoints + 1)
    | none => (none, m.numPoints)
  let (nodes, vals, outs) :=
    runNodes m.sigVals pt? m.frontier m.sync 0 nodes vals (.mkEmpty nodes.size)
  let verdicts := (outs[root]!).map fun o => { time := o.t, robustness := o.v }
  ({ m with nodes, vals, numPoints }, verdicts)

/-- Store `v` as the current value of signal `i` (in place). -/
private def setSignal (m : Monitor) (i : Nat) (v : Float) : Monitor :=
  let sigVals := m.sigVals
  let defined := m.defined
  let m := { m with sigVals := .empty, defined := #[] }
  if defined[i]! then
    { m with sigVals := sigVals.set! i v, defined }
  else
    { m with sigVals := sigVals.set! i v, defined := defined.set! i true,
             numDefined := m.numDefined + 1 }

/-- Close the trace point at time `t`: evaluate if every signal has a value. -/
private def finishPoint (m : Monitor) (t : Float) : Monitor × Array Verdict :=
  let m := { m with frontier := t }
  if m.ready then m.step (some t) else (m, #[])

/-- Set the current values of signals without creating a trace point (e.g. to
carry known values over into a freshly created monitor). Names not used by the
formula are ignored. -/
def setValues (m : Monitor) (values : Array (String × Float)) : Monitor :=
  values.foldl (init := m) fun m (name, v) =>
    match m.sigIndex[name]? with
    | some i => m.setSignal i v
    | none => m

/-- Declare that no future sample will have a time below `t` (e.g. the clock
has reached `t`), and return the verdicts that this completes. Has no effect
if `t` is not beyond the latest point or declaration. -/
def advance (m : Monitor) (t : Float) : Monitor × Array Verdict :=
  if t ≤ m.frontier then (m, #[])
  else { m with frontier := t }.step none

/-- Record a set of simultaneous samples at time `t` (one trace point).

Returns the verdicts that became available, in point order: for a past-time
formula exactly the verdict at `t`; with future operators, verdicts for
earlier points whose windows are now complete (possibly none). No trace point
is created if none of the names is used by the formula (then this acts as
`advance t`) or some signal has not yet received a value. Names not used by
the formula are ignored. -/
def updateMany (m : Monitor) (t : Float) (samples : Array (String × Float)) :
    Except MonitorError (Monitor × Array Verdict) := do
  if t < m.frontier then throw (.outOfOrder m.frontier t)
  let mut m := m
  let mut relevant := false
  for (name, v) in samples do
    if let some i := m.sigIndex[name]? then
      relevant := true
      m := m.setSignal i v
  -- A sample of unrelated signals creates no point, but time has still passed.
  if relevant then return m.finishPoint t else return m.advance t

/-- Record a single sample of signal `name` at time `t`; see `updateMany`. -/
def update (m : Monitor) (t : Float) (name : String) (value : Float) :
    Except MonitorError (Monitor × Array Verdict) :=
  m.updateMany t #[(name, value)]

end Monitor
end Monitor.STL
