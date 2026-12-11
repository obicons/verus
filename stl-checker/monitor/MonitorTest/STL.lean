import Monitor.STL
import MonitorTest.Rpc
import MonitorTest.Config

/-!
Differential test: compares the online monitor against a brute-force
evaluator of the same semantics on random formulas and traces.
-/

open Monitor.STL

namespace Ref

def evalExpr (env : String → Float) : Expr → Float
  | .sig n => env n
  | .const c => c
  | .add a b => evalExpr env a + evalExpr env b
  | .sub a b => evalExpr env a - evalExpr env b
  | .mul a b => evalExpr env a * evalExpr env b
  | .neg a => -(evalExpr env a)
  | .abs a => (evalExpr env a).abs

def within (I : Interval) (age : Float) : Bool := I.lo ≤ age && age ≤ I.hi

/-- Robustness of `φ` at every point of the trace, by brute force. -/
def eval (ts : Array Float) (envs : Array (String → Float)) : Formula → Array Float
  | .tt => ts.map fun _ => Float.inf
  | .ff => ts.map fun _ => -Float.inf
  | .pred l op r => envs.map fun env =>
      match op with
      | .lt | .le => evalExpr env r - evalExpr env l
      | .gt | .ge => evalExpr env l - evalExpr env r
  | .not φ => (eval ts envs φ).map (- ·)
  | .and φ ψ => (eval ts envs φ).zipWith min (eval ts envs ψ)
  | .or φ ψ => (eval ts envs φ).zipWith max (eval ts envs ψ)
  | .implies φ ψ => ((eval ts envs φ).map (- ·)).zipWith max (eval ts envs ψ)
  | .prev φ =>
    let v := eval ts envs φ
    (Array.range ts.size).map fun j => if j == 0 then -Float.inf else v[j-1]!
  | .once I φ =>
    let v := eval ts envs φ
    (Array.range ts.size).map fun j => Id.run do
      let mut r := -Float.inf
      for i in [0:j+1] do
        if within I (ts[j]! - ts[i]!) then r := max r v[i]!
      return r
  | .historically I φ =>
    let v := eval ts envs φ
    (Array.range ts.size).map fun j => Id.run do
      let mut r := Float.inf
      for i in [0:j+1] do
        if within I (ts[j]! - ts[i]!) then r := min r v[i]!
      return r
  | .since I φ ψ =>
    let vφ := eval ts envs φ
    let vψ := eval ts envs ψ
    (Array.range ts.size).map fun j => Id.run do
      let mut r := -Float.inf
      for i in [0:j+1] do
        if within I (ts[j]! - ts[i]!) then
          let mut c := vψ[i]!
          for k in [i+1:j+1] do c := min c vφ[k]!
          r := max r c
      return r
  | .eventually I φ =>
    let v := eval ts envs φ
    (Array.range ts.size).map fun j => Id.run do
      let mut r := -Float.inf
      for i in [j:ts.size] do
        if within I (ts[i]! - ts[j]!) then r := max r v[i]!
      return r
  | .always I φ =>
    let v := eval ts envs φ
    (Array.range ts.size).map fun j => Id.run do
      let mut r := Float.inf
      for i in [j:ts.size] do
        if within I (ts[i]! - ts[j]!) then r := min r v[i]!
      return r
  | .until I φ ψ =>
    let vφ := eval ts envs φ
    let vψ := eval ts envs ψ
    (Array.range ts.size).map fun j => Id.run do
      let mut r := -Float.inf
      for i in [j:ts.size] do
        if within I (ts[i]! - ts[j]!) then
          let mut c := vψ[i]!
          for k in [j:i] do c := min c vφ[k]!
          r := max r c
      return r

end Ref

abbrev Gen := StateM StdGen

def rand (lo hi : Nat) : Gen Nat := modifyGet fun g => randNat g lo hi

def pick {α} [Inhabited α] (xs : Array α) : Gen α := do
  return xs[← rand 0 (xs.size - 1)]!

def genInterval : Gen Interval := do
  let lo ← pick #[0, 0, 0.5, 1, 2]
  let hi ← pick #[lo, lo + 1, lo + 3, Float.inf]
  return ⟨lo, hi⟩

def genBoundedInterval : Gen Interval := do
  let lo ← pick #[0, 0, 0.5, 1, 2]
  let hi ← pick #[lo, lo + 0.5, lo + 1, lo + 3]
  return ⟨lo, hi⟩

def genAtom : Gen Formula := do
  let s ← pick #["x", "y"]
  let c : Float := (← rand 0 6).toFloat
  match ← rand 0 3 with
  | 0 => return .gt s (.const c)
  | 1 => return .le s (.const c)
  | 2 => return .ge ("x" - "y") (.const (c - 3))
  | _ => return .lt (.abs s) (.const c)

partial def genFormula (depth : Nat) : Gen Formula := do
  if depth == 0 then return ← genAtom
  match ← rand 0 13 with
  | 0 => genAtom
  | 1 => return .not (← genFormula (depth - 1))
  | 2 => return .and (← genFormula (depth - 1)) (← genFormula (depth - 1))
  | 3 => return .or (← genFormula (depth - 1)) (← genFormula (depth - 1))
  | 4 => return .implies (← genFormula (depth - 1)) (← genFormula (depth - 1))
  | 5 => return .prev (← genFormula (depth - 1))
  | 6 => return .once (← genInterval) (← genFormula (depth - 1))
  | 7 => return .historically (← genInterval) (← genFormula (depth - 1))
  | 8 => return .since (← genInterval) (← genFormula (depth - 1)) (← genFormula (depth - 1))
  | 9 | 10 => return .eventually (← genBoundedInterval) (← genFormula (depth - 1))
  | 11 => return .always (← genBoundedInterval) (← genFormula (depth - 1))
  | _ => return .until (← genBoundedInterval) (← genFormula (depth - 1)) (← genFormula (depth - 1))

/-- Sometimes wrap in a top-level `G` (checked at every point). -/
def genTop : Gen Formula := do
  let φ ← genFormula 3
  return if (← rand 0 3) == 0 then .always .unbounded φ else φ

def genTrace (n : Nat) : Gen (Array (Float × Array (String × Float))) := do
  let mut t : Float := 0
  let mut out := #[]
  for k in [0:n] do
    t := t + (← pick #[0, 0.25, 0.5, 1, 1.5])
    let xv := (← rand 0 6).toFloat
    let yv := (← rand 0 6).toFloat
    let samples ← if k == 0 then pure #[("x", xv), ("y", yv)] else
      match ← rand 0 3 with
      | 0 => pure #[("x", xv), ("y", yv)]
      | 1 => pure #[("x", xv)]
      | 2 => pure #[("y", yv)]
      | _ => pure #[("z", xv)]  -- irrelevant signal: ignored
    out := out.push (t, samples)
  return out

/-- Run one case; returns an error description on mismatch.

Checks that, once the stream ends, every point got exactly one verdict, in
order, equal to the reference value; and that verdicts are timely: after each
step, every point more than `horizon` older than the frontier has its
verdict, and past-time formulas get theirs immediately. -/
def runCase (φ : Formula) (samplesTrace : Array (Float × Array (String × Float)))
    (advances : Array Bool) : Except String Unit := do
  let mut m ← (Monitor.create φ).mapError toString
  let H := m.horizon
  let mut ts : Array Float := #[]
  let mut envs : Array (String → Float) := #[]
  let mut x : Float := 0
  let mut y : Float := 0
  let mut got : Array Verdict := #[]
  let mut frontier := -Float.inf
  for h : k in [0:samplesTrace.size] do
    let (t, samples) := samplesTrace[k]
    if advances[k]! then
      -- The clock reaches `t` before the sample does.
      let (m', vs) := m.advance t
      m := m'
      got := got ++ vs
      frontier := max frontier t
    for (n, v) in samples do
      if n == "x" then x := v
      if n == "y" then y := v
    let (m', vs) ← (m.updateMany t samples).mapError toString
    m := m'
    got := got ++ vs
    if m.ready then
      frontier := t
      -- Only samples of signals the formula uses create points.
      if samples.any (fun (n, _) => m.signals.contains n) then
        ts := ts.push t
        let (xv, yv) := (x, y)
        envs := envs.push fun n => if n == "x" then xv else yv
    let due := (ts.filter (· + H < frontier)).size
    if got.size < due then
      throw s!"late: {got.size} verdicts at frontier {frontier}, {due} due"
    if !m.body.hasFuture && got.size != ts.size then
      throw s!"past-time formula: {got.size} verdicts for {ts.size} points"
  let (_, vs) := m.advance Float.inf
  got := got ++ vs
  if got.size != ts.size then throw s!"{got.size} verdicts for {ts.size} points"
  let expected := Ref.eval ts envs (φ.topLevelAlways?.getD φ)
  for h : i in [0:got.size] do
    if got[i].time != ts[i]! then throw s!"verdict {i} is for time {got[i].time}, not {ts[i]!}"
    if got[i].robustness != expected[i]! then
      throw s!"point {i} (t={ts[i]!}): monitor {got[i].robustness}, reference {expected[i]!}"

def main : IO UInt32 := do
  let mut g := mkStdGen 2026
  let mut failures := 0
  let cases := 3000
  for _ in [0:cases] do
    let ((φ, trace, advances), g') := (do
      let φ ← genTop
      let n ← rand 1 60
      let trace ← genTrace n
      let advances ← (Array.range n).mapM fun _ => return (← rand 0 2) == 0
      return (φ, trace, advances)).run g
    g := g'
    if let .error e := runCase φ trace advances then
      failures := failures + 1
      if failures ≤ 5 then IO.eprintln s!"FAIL {φ}\n  {e}"
    -- The parser must accept the printer's output.
    match Parse.formula? (toString φ) with
    | .ok ψ =>
      if toString ψ != toString φ then
        failures := failures + 1
        IO.eprintln s!"FAIL parse round-trip: {φ} ↦ {ψ}"
    | .error e =>
      failures := failures + 1
      IO.eprintln s!"FAIL parse {φ}: {e}"
  -- Error handling.
  let m ← IO.ofExcept (Monitor.create (.gt "x" 0))
  let (m, _) ← IO.ofExcept (m.update 5 "x" 1)
  if (m.update 4 "x" 1).toOption.isSome then
    IO.eprintln "FAIL: out-of-order sample accepted"; failures := failures + 1
  if (Monitor.create (.once ⟨2, 1⟩ .tt)).toOption.isSome then
    IO.eprintln "FAIL: malformed interval accepted"; failures := failures + 1
  for (src, ok) in [("G (x > 0 -> F[0, 20] x < 0)", true), ("F x > 0", false),
                    ("G[0, 5] (x > 0 -> F x < 0)", false), ("G[1, inf] x > 0", false),
                    ("y > 0 && G x > 0", false), ("x > 0 U[0, 2] y > 0", true)] do
    match Parse.formula? src with
    | .ok φ =>
      if (Monitor.create φ).toOption.isSome != ok then
        IO.eprintln s!"FAIL: create '{src}' should {if ok then "succeed" else "fail"}"
        failures := failures + 1
    | .error e => IO.eprintln s!"FAIL: parse '{src}': {e}"; failures := failures + 1
  -- ASCII syntax.
  let asciiCases : List (String × String) := [
    ("brake > 0.5 -> once[0, 2] speed < 5",
     "(brake > 0.500000 → ◇⁻[0.000000, 2.000000] speed < 5.000000)"),
    ("historically[1,inf] (x - y >= 0 && !prev z <= 1) || (a + 1) * 2 < |b|  # comment",
     "(□⁻[1.000000, ∞] ((x - y) ≥ 0.000000 ∧ ¬⊖z ≤ 1.000000) ∨ ((a + 1.000000) * 2.000000) < |b|)"),
    ("x > 1 since y > 2 since[0, 3] true", "((x > 1.000000 S[0.000000, ∞] y > 2.000000) S[0.000000, 3.000000] ⊤)"),
    ("G ((x > 0) -> F[0,20] (x < 0))",
     "□[0.000000, ∞] (x > 0.000000 → ◇[0.000000, 20.000000] x < 0.000000)"),
    ("x > 1 until[0, 2] always[1,2] y < 3 U z > 0",
     "((x > 1.000000 U[0.000000, 2.000000] □[1.000000, 2.000000] y < 3.000000) U[0.000000, ∞] z > 0.000000)"),
    ("F > 1", ""),  -- reserved
    ("a -> b > 1 -> c > 1e-3", "")]  -- `a` alone is not a formula
  for (src, expected) in asciiCases do
    match Parse.formula? src, expected with
    | .ok φ, "" => failures := failures + 1; IO.eprintln s!"FAIL parse '{src}' should fail, got {φ}"
    | .ok φ, exp =>
      if toString φ != exp then
        failures := failures + 1; IO.eprintln s!"FAIL parse '{src}': {φ}"
    | .error _, "" => pure ()
    | .error e, _ => failures := failures + 1; IO.eprintln s!"FAIL parse '{src}': {e}"
  failures := failures + (← MonitorTest.Rpc.run)
  failures := failures + (← MonitorTest.Config.run)
  IO.println s!"{cases} random cases, {failures} failures"
  return if failures == 0 then 0 else 1
