import Monitor.Config

/-! Tests for configuration parsing and weighted formula selection. -/

open Monitor.Config Monitor.STL

namespace MonitorTest.Config

def expectOk (name yaml : String) (check : Array Entry → Bool) : IO Nat := do
  match parse yaml with
  | .ok es => if check es then return 0 else IO.eprintln s!"FAIL config {name}: wrong result"; return 1
  | .error e => IO.eprintln s!"FAIL config {name}: {e}"; return 1

def expectErr (name yaml : String) : IO Nat := do
  match parse yaml with
  | .ok _ => IO.eprintln s!"FAIL config {name}: accepted"; return 1
  | .error _ => return 0

def run : IO Nat := do
  let mut fails := 0
  fails := fails + (← expectOk "example" "\
-  formula: brake > 0.5 -> once[0, 2] speed < 5
   weight: 3
-  formula: historically[0, 10] speed >= 0
   weight: 4
" fun es => es.size == 2 && es[0]!.weight == 3 && es[1]!.weight == 4 &&
            toString es[0]!.formula == "(brake > 0.500000 → ◇⁻[0.000000, 2.000000] speed < 5.000000)")
  fails := fails + (← expectOk "quoting, comments, floats, block scalars" "\
# formulas
- formula: '|x| < 3'   # quoted: a leading | is a YAML block indicator
  weight: 0.5
- formula: >-
    x > 1 &&
    prev y < 2
  weight: 0
" fun es => es.size == 2 && es[0]!.weight == 0.5 && es[1]!.weight == 0 &&
            toString es[1]!.formula == "(x > 1.000000 ∧ ⊖y < 2.000000)")
  fails := fails + (← expectErr "empty file" "")
  fails := fails + (← expectErr "empty list" "[]")
  fails := fails + (← expectErr "not a list" "formula: x > 1\nweight: 1\n")
  fails := fails + (← expectErr "missing weight" "- formula: x > 1\n")
  fails := fails + (← expectErr "negative weight" "- formula: x > 1\n  weight: -1\n")
  fails := fails + (← expectErr "all weights zero" "- formula: x > 1\n  weight: 0\n")
  fails := fails + (← expectErr "bad formula" "- formula: x >\n  weight: 1\n")
  fails := fails + (← expectErr "bad interval" "- formula: once[2, 1] x > 1\n  weight: 1\n")

  -- Weighted selection: frequencies match weights; zero weights never drawn.
  let n := 200000
  let mut counts := #[0, 0, 0, 0]
  let mut g := mkStdGen 7
  for _ in [0:n] do
    let (i, g') := pickWeighted #[3, 0, 4, 0] g
    g := g'
    counts := counts.modify i (· + 1)
  let f0 := counts[0]!.toFloat / n.toFloat
  unless counts[1]! == 0 && counts[3]! == 0 && (f0 - 3 / 7).abs < 0.005 do
    IO.eprintln s!"FAIL pickWeighted: counts {counts}"; fails := fails + 1

  -- `setValues` seeds a fresh monitor: the first sample yields a verdict.
  let some m := (Monitor.create (.and (.gt "x" 0) (.gt "y" 0))).toOption | return fails + 1
  let m := m.setValues #[("y", 2), ("unused", 5)]
  match m.update 1 "x" 3 with
  | .ok (_, #[v]) =>
    unless v.robustness == 2 do IO.eprintln s!"FAIL setValues: {v}"; fails := fails + 1
  | _ => IO.eprintln "FAIL setValues: no verdict"; fails := fails + 1
  return fails

end MonitorTest.Config
